/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                           License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2013, OpenCV Foundation, all rights reserved.
// Third party copyrights are property of their respective owners.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
//   * Redistribution's of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//
//   * Redistribution's in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//
//   * The name of the copyright holders may not be used to endorse or promote products
//     derived from this software without specific prior written permission.
//
// This software is provided by the copyright holders and contributors "as is" and
// any express or implied warranties, including, but not limited to, the implied
// warranties of merchantability and fitness for a particular purpose are disclaimed.
// In no event shall the OpenCV Foundation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages
// (including, but not limited to, procurement of substitute goods or services;
// loss of use, data, or profits; or business interruption) however caused
// and on any theory of liability, whether in contract, strict liability,
// or tort (including negligence or otherwise) arising in any way out of
// the use of this software, even if advised of the possibility of such damage.
//
//M*/
#include "precomp.hpp"
#include <climits>
#include <algorithm>

#define dprintf(x)
#define print_matrix(x)

namespace cv
{

using std::vector;

#ifdef ALEX_DEBUG
static void print_simplex_state(const Mat& c,const Mat& b,double v,const std::vector<int> N,const std::vector<int> B){
    printf("\tprint simplex state\n");

    printf("v=%g\n",v);

    printf("here c goes\n");
    print_matrix(c);

    printf("non-basic: ");
    print(Mat(N));
    printf("\n");

    printf("here b goes\n");
    print_matrix(b);
    printf("basic: ");

    print(Mat(B));
    printf("\n");
}
#else
#define print_simplex_state(c,b,v,N,B)
#endif

// A number with 32 digits (hi+lo), because the 16 digits of double are not enough for every problem. scale is the
// largest number that went into it: without it, a rounding error looks like a small real number.
struct DoubleDouble
{
    double hi,lo,scale;
    DoubleDouble(double x=0):hi(x),lo(0),scale(std::abs(x)){}
    DoubleDouble(double x,double y,double scale_):hi(x+y),lo(0),scale(scale_){
        if(std::isfinite(hi)){
            const double v=hi-x;
            lo=(x-(hi-v))+(y-v);
        }
    }
    operator double() const { return hi; }
};
template<> class DataType<DoubleDouble> //for Mat_<DoubleDouble>
{
public:
    typedef double channel_type;
    enum { depth=CV_64F, channels=3, type=CV_64FC3 };
};

static DoubleDouble divide(const DoubleDouble& x,const DoubleDouble& y){
    const double q=x.hi/y.hi;
    if(!std::isfinite(q)){
        return DoubleDouble(q,0.0,x.scale/std::abs(y.hi));
    }
    const double rest=std::fma(-q,y.hi,x.hi)+(x.lo-q*y.lo);
    return DoubleDouble(q,rest/y.hi,x.scale/std::abs(y.hi));
}

// Subtracts x*y from the row a. A result that is only rounding error becomes 0.
static void subtract_row(DoubleDouble* a,const DoubleDouble& x,const DoubleDouble* y,int n){
    for(int j=0;j<n;j++){
        //p_err and s_err are the rounding errors of p and s, so these lines must not be simplified
        const double p=x.hi*y[j].hi;
        if(!std::isfinite(a[j].hi) || !std::isfinite(p)){
            a[j]=DoubleDouble(a[j].hi-p,0.0,std::max(a[j].scale,std::abs(x.hi)*y[j].scale));
            continue;
        }
        const double p_err=std::fma(x.hi,y[j].hi,-p)+(x.hi*y[j].lo+x.lo*y[j].hi);
        const double s=a[j].hi-p,t=s-a[j].hi,s_err=(a[j].hi-(s-t))-(p+t);
        DoubleDouble res(s,s_err+(a[j].lo-p_err),std::max(a[j].scale,std::abs(x.hi)*y[j].scale));
        const double left=std::abs(res.hi),size=std::abs(a[j].hi);
        //1e-19 removes rounding errors of this subtraction: two different doubles differ in the first 17 digits
        //1e-30 removes rounding errors of the steps before, which are small against scale, but not always against size
        //1e-12 keeps small numbers that are real: scale only grows, so after many steps it is too large to decide alone
        if(left<1e-19*size || (left<1e-30*res.scale && left<1e-12*size)){
            res.hi=res.lo=0;
        }
        a[j]=res;
    }
}

/**Due to technical considerations, the format of input b and c is somewhat special:
 *both b and c should be one column bigger than corresponding b and c of linear problem and the leftmost column will be used internally
 by this procedure - it should not be cleaned before the call to procedure and may contain mess after
 it also initializes N and B and does not make any assumptions about their init values
 * @return SOLVELP_UNFEASIBLE if problem is unfeasible, SOLVELP_LOST if x_0 cannot leave the basis, 0 if feasible.
*/
static int initialize_simplex(Mat_<DoubleDouble>& c, Mat_<DoubleDouble>& b,double& v,vector<int>& N,vector<int>& B,
        vector<unsigned int>& indexToRow,double constr_eps);
static inline void pivot(Mat_<DoubleDouble>& c,Mat_<DoubleDouble>& b,double& v,vector<int>& N,vector<int>& B,int leaving_index,
        int entering_index,vector<unsigned int>& indexToRow);
/**@return SOLVELP_UNBOUNDED means the problem is unbdd, SOLVELP_MULTI means multiple solutions, SOLVELP_SINGLE means one solution.
 */
static int inner_simplex(Mat_<DoubleDouble>& c, Mat_<DoubleDouble>& b,double& v,vector<int>& N,vector<int>& B,vector<unsigned int>& indexToRow);
static void swap_columns(Mat_<DoubleDouble>& A,int col1,int col2);
#define SWAP(type,a,b) {type tmp=(a);(a)=(b);(b)=tmp;}

//return codes:-2 (no_sol - unbdd),-1(no_sol - unfsbl), 0(single_sol), 1(multiple_sol=>least_l2_norm)
int solveLP(InputArray Func_, InputArray Constr_, OutputArray z_, double constr_eps)
{
    dprintf(("call to solveLP\n"));

    //sanity check (size, type, no. of channels)
    CV_Assert(Func_.type()==CV_64FC1 || Func_.type()==CV_32FC1);
    CV_Assert(Constr_.type()==CV_64FC1 || Constr_.type()==CV_32FC1);
    CV_Assert((Func_.rows()==1 && (Constr_.cols()-Func_.cols()==1))||
            (Func_.cols()==1 && (Constr_.cols()-Func_.rows()==1)));
    if (z_.fixedType())
        CV_CheckType(z_.type(), z_.type() == CV_64FC1 || z_.type() == CV_32FC1 || z_.type() == CV_32SC1, "");

    Mat_<double> Func = Func_.getMat();
    Mat_<double> Constr = Constr_.getMat();

    //copy arguments for we will shall modify them
    Mat_<DoubleDouble> bigC(1,(int)Func.total()+1),bigB(Constr.rows,Constr.cols+1);
    std::copy(Func.begin(),Func.end(),bigC[0]+1);
    for(int i=0;i<Constr.rows;i++){
        std::copy(Constr[i],Constr[i]+Constr.cols,bigB[i]+1);
    }
    double v=0;
    vector<int> N,B;
    vector<unsigned int> indexToRow;

    int res=initialize_simplex(bigC,bigB,v,N,B,indexToRow,constr_eps);
    if(res<0){
        return res;
    }
    Mat_<DoubleDouble> c=bigC.colRange(1,bigC.cols),
        b=bigB.colRange(1,bigB.cols);

    if((res=inner_simplex(c,b,v,N,B,indexToRow))<0){
        return res;
    }

    //return the optimal solution
    Mat z(c.cols,1,CV_64FC1);
    MatIterator_<double> it=z.begin<double>();
    unsigned int nsize = (unsigned int)N.size();
    for(int i=1;i<=c.cols;i++,it++){
        if(indexToRow[i]<nsize){
            *it=0;
        }else{
            *it=b(indexToRow[i]-nsize,b.cols-1);
        }
    }

    z.copyTo(z_);

    //check constraints feasibility; z and the products are rounded, so large numbers need more than constr_eps
    for(int i=0;i<z.rows;i++){
        const double zi=z.at<double>(i);
        if(!std::isfinite(zi) || !(zi>=-constr_eps)){
            return SOLVELP_LOST;
        }
    }
    const Mat_<double> A=Constr.colRange(0,z.rows),prod=A*z,size=abs(A)*z;
    for(int i=0;i<Constr.rows;i++){
        if(!std::isfinite(size(i)) || !(prod(i)-Constr(i,z.rows)<=constr_eps+z.rows*DBL_EPSILON*size(i))){
            return SOLVELP_LOST;
        }
    }

    return res;
}

int solveLP(InputArray Func, InputArray Constr, OutputArray z)
{
    return solveLP(Func, Constr, z, 1e-12);
}

static int initialize_simplex(Mat_<DoubleDouble>& c, Mat_<DoubleDouble>& b,double& v,vector<int>& N,vector<int>& B,
        vector<unsigned int>& indexToRow,double constr_eps){
    N.resize(c.cols);
    N[0]=0;
    for (std::vector<int>::iterator it = N.begin()+1 ; it != N.end(); ++it){
        *it=it[-1]+1;
    }
    B.resize(b.rows);
    B[0]=(int)N.size();
    for (std::vector<int>::iterator it = B.begin()+1 ; it != B.end(); ++it){
        *it=it[-1]+1;
    }
    indexToRow.resize(c.cols+b.rows);
    indexToRow[0]=0;
    for (std::vector<unsigned int>::iterator it = indexToRow.begin()+1 ; it != indexToRow.end(); ++it){
        *it=it[-1]+1;
    }
    v=0;

    int k=0;
    {
        double min=DBL_MAX;
        for(int i=0;i<b.rows;i++){
            if(b(i,b.cols-1)<min){
                min=b(i,b.cols-1);
                k=i;
            }
        }
    }

    if(b(k,b.cols-1)>=0){
        N.erase(N.begin());
        for (std::vector<unsigned int>::iterator it = indexToRow.begin()+1 ; it != indexToRow.end(); ++it){
            --(*it);
        }
        return 0;
    }

    Mat_<DoubleDouble> old_c=c.clone();
    c.setTo(0);
    c(0,0)=-1;
    for(int i=0;i<b.rows;i++){
        b(i,0)=-1;
    }

    print_simplex_state(c,b,v,N,B);

    dprintf(("\tWE MAKE PIVOT\n"));
    pivot(c,b,v,N,B,k,0,indexToRow);

    print_simplex_state(c,b,v,N,B);

    inner_simplex(c,b,v,N,B,indexToRow);

    dprintf(("\tAFTER INNER_SIMPLEX\n"));
    print_simplex_state(c,b,v,N,B);

    unsigned int nsize = (unsigned int)N.size();
    if(indexToRow[0]>=nsize){
        int iterator_offset=indexToRow[0]-nsize;
        if(!(b(iterator_offset,b.cols-1)<=constr_eps)){ //or NaN, if a right-hand side is -inf
            return SOLVELP_UNFEASIBLE;
        }
        b(iterator_offset,b.cols-1)=0; //or the pivot can make another right-hand side negative
        int entering_index=0;
        for(int j=1;j<b.cols-1;j++){ //the largest coefficient, because any other can be 0
            if(std::abs(b(iterator_offset,j).hi)>std::abs(b(iterator_offset,entering_index).hi)){
                entering_index=j;
            }
        }
        if(b(iterator_offset,entering_index)==0){
            return SOLVELP_LOST;
        }
        pivot(c,b,v,N,B,iterator_offset,entering_index,indexToRow);
    }

    vector<int>::iterator iterator;
    {
        int iterator_offset=indexToRow[0];
        iterator=N.begin()+iterator_offset;
        std::iter_swap(iterator,N.begin());
        SWAP(int,indexToRow[*iterator],indexToRow[0]);
        swap_columns(c,iterator_offset,0);
        swap_columns(b,iterator_offset,0);
    }

    dprintf(("after swaps\n"));
    print_simplex_state(c,b,v,N,B);

    //start from 1, because we ignore x_0
    c.setTo(0);
    v=0;
    for(int I=1;I<old_c.cols;I++){
        if(indexToRow[I]<nsize){
            dprintf(("I=%d from nonbasic\n",I));
            int iterator_offset=indexToRow[I];
            subtract_row(&c(0,iterator_offset),-1,&old_c(0,I),1);
            print_matrix(c);
        }else{
            dprintf(("I=%d from basic\n",I));
            int iterator_offset=indexToRow[I]-nsize;
            subtract_row(c[0],old_c(0,I),b[iterator_offset],c.cols);
            v+=old_c(0,I)*b(iterator_offset,b.cols-1);
            print_matrix(c);
        }
    }

    dprintf(("after restore\n"));
    print_simplex_state(c,b,v,N,B);

    N.erase(N.begin());
    for (std::vector<unsigned int>::iterator it = indexToRow.begin()+1 ; it != indexToRow.end(); ++it){
        --(*it);
    }
    return 0;
}

static int inner_simplex(Mat_<DoubleDouble>& c, Mat_<DoubleDouble>& b,double& v,vector<int>& N,vector<int>& B,vector<unsigned int>& indexToRow){

    for(;;){
        MatIterator_<DoubleDouble> pos_ptr;
        int e=-1,pos_ctr=0,min_var=INT_MAX;
        bool all_nonzero=true;
        for(pos_ptr=c.begin();pos_ptr!=c.end();pos_ptr++,pos_ctr++){
            if(std::isnan((*pos_ptr).hi)){
                return SOLVELP_LOST;
            }
            if(*pos_ptr==0){
                all_nonzero=false;
            }
            if(*pos_ptr>0){
                if(N[pos_ctr]<min_var){
                    e=pos_ctr;
                    min_var=N[pos_ctr];
                }
            }
        }
        if(e==-1){
            dprintf(("hello from e==-1\n"));
            print_matrix(c);
            if(all_nonzero==true){
                return SOLVELP_SINGLE;
            }else{
                return SOLVELP_MULTI;
            }
        }

        int l=-1;
        min_var=INT_MAX;
        DoubleDouble min=DBL_MAX;
        int row_it=0;
        MatIterator_<DoubleDouble> min_row_ptr=b.begin();
        for(MatIterator_<DoubleDouble> it=b.begin();it!=b.end();it+=b.cols,row_it++){
            DoubleDouble myite=0;
            //check constraints, select the tightest one, reinforcing Bland's rule
            if((myite=it[e])>0){
                const DoubleDouble val=divide(it[b.cols-1],myite);
                const double diff=(val.hi-min.hi)+(val.lo-min.lo);
                if(diff<0 || (diff==0 && B[row_it]<min_var)){
                    min_var=B[row_it];
                    min_row_ptr=it;
                    min=val;
                    l=row_it;
                }
            }
        }
        if(l==-1){
            return SOLVELP_UNBOUNDED;
        }
        dprintf(("the tightest constraint is in row %d with %g\n",l,min.hi));

        pivot(c,b,v,N,B,l,e,indexToRow);

        dprintf(("objective, v=%g\n",v));
        print_matrix(c);
        dprintf(("constraints\n"));
        print_matrix(b);
        dprintf(("non-basic: "));
        print_matrix(Mat(N));
        dprintf(("basic: "));
        print_matrix(Mat(B));
    }
}

static inline void pivot(Mat_<DoubleDouble>& c,Mat_<DoubleDouble>& b,double& v,vector<int>& N,vector<int>& B,
        int leaving_index,int entering_index,vector<unsigned int>& indexToRow){
    DoubleDouble Coef=b(leaving_index,entering_index);
    for(int i=0;i<b.cols;i++){
        if(i==entering_index){
            b(leaving_index,i)=divide(1,Coef);
        }else{
            b(leaving_index,i)=divide(b(leaving_index,i),Coef);
        }
    }

    for(int i=0;i<b.rows;i++){
        DoubleDouble coef=b(i,entering_index);
        if(i!=leaving_index && coef!=0){ //a row with coef 0 stays the same, and this 0 keeps its scale
            b(i,entering_index)=0;
            subtract_row(b[i],coef,b[leaving_index],b.cols);
        }
    }

    //objective function
    Coef=c(0,entering_index);
    c(0,entering_index)=0;
    subtract_row(c[0],Coef,b[leaving_index],b.cols-1);
    dprintf(("v was %g\n",v));
    v+=Coef*b(leaving_index,b.cols-1);

    SWAP(int,N[entering_index],B[leaving_index]);
    SWAP(int,indexToRow[N[entering_index]],indexToRow[B[leaving_index]]);
}

static inline void swap_columns(Mat_<DoubleDouble>& A,int col1,int col2){
    for(int i=0;i<A.rows;i++){
        DoubleDouble tmp=A(i,col1);
        A(i,col1)=A(i,col2);
        A(i,col2)=tmp;
    }
}
}
