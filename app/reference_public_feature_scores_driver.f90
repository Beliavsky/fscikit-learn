program reference_public_feature_scores_driver
 use sklearn_common,only:dp
 use sklearn_feature_selection,only:f_classif,chi2,f_regression,univariate_classification_scores,univariate_regression_scores
 use sklearn_csc,only:csc_matrix
 use sklearn_sparse,only:csr_matrix
 implicit none
 type(csc_matrix)::x
 type(csr_matrix)::rows
 real(dp),allocatable::y(:),dense(:,:),scores(:),paired(:),pvalues(:)
 integer,allocatable::yi(:),before(:),after(:)
 integer::u,v,family,storage,centered,finite,ny,ns
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
 read(u,*)family,storage,centered,finite;read(u,*)ny;allocate(y(ny));read(u,*)y
 if(family/=2)then;allocate(yi(ny));yi=int(y);end if
 call read_csc(x)
 rows%n_rows=x%n_rows;rows%n_cols=x%n_cols;rows%indptr=x%indptr;rows%indices=x%indices;rows%data=x%data
 if(storage==0)dense=x%to_dense()
 call random_seed(size=ns);allocate(before(ns),after(ns));call random_seed(get=before)
 if(family==0)then
  if(storage==0)then;scores=f_classif(dense,yi);call univariate_classification_scores(dense,yi,paired,pvalues)
  else if(storage==1)then;scores=f_classif(rows,yi);call univariate_classification_scores(rows,yi,paired,pvalues)
  else;scores=f_classif(x,yi);call univariate_classification_scores(x,yi,paired,pvalues)
  end if
 else if(family==1)then
  if(storage==0)then;scores=chi2(dense,yi);call univariate_classification_scores(dense,yi,paired,pvalues,'chi2')
  else if(storage==1)then;scores=chi2(rows,yi);call univariate_classification_scores(rows,yi,paired,pvalues,'chi2')
  else;scores=chi2(x,yi);call univariate_classification_scores(x,yi,paired,pvalues,'chi2')
  end if
 else
  if(storage==0)then
   scores=f_regression(dense,y,centered/=0,finite/=0)
   call univariate_regression_scores(dense,y,paired,pvalues,centered/=0,finite/=0)
  else if(storage==1)then
   scores=f_regression(rows,y,centered/=0,finite/=0)
   call univariate_regression_scores(rows,y,paired,pvalues,centered/=0,finite/=0)
  else
   scores=f_regression(x,y,centered/=0,finite/=0)
   call univariate_regression_scores(x,y,paired,pvalues,centered/=0,finite/=0)
  end if
 end if
 write(v,*)'BEGIN',1;call emit('scores',scores);call emit('paired',paired);call emit_csc('input',x)
 call random_seed(get=after);call emit('preserved',real([merge(1,0,all(before==after))],dp));write(v,*)'END',1
contains
 subroutine read_csc(a)
  type(csc_matrix),intent(out)::a
  integer::n,pointers
  read(u,*)a%n_rows,a%n_cols,n,pointers;allocate(a%indptr(pointers),a%indices(n),a%data(n))
  read(u,*)a%indptr;read(u,*)a%indices;read(u,*)a%data
 end subroutine
 subroutine emit_dense(name,a)
  character(*),intent(in)::name
  real(dp),intent(in)::a(:,:)
  call emit(name//'_shape',real(shape(a),dp));call emit(name//'_ptr',[real(dp)::]);call emit(name//'_idx',[real(dp)::])
  call emit(name//'_data',reshape(a,[size(a)]))
 end subroutine
 subroutine emit_csc(name,a)
  character(*),intent(in)::name
  type(csc_matrix),intent(in)::a
  call emit(name//'_shape',real([a%n_rows,a%n_cols],dp));call emit(name//'_ptr',real(a%indptr,dp))
  call emit(name//'_idx',real(a%indices,dp));call emit(name//'_data',a%data)
 end subroutine
 subroutine emit_csr(name,a)
  character(*),intent(in)::name
  type(csr_matrix),intent(in)::a
  call emit(name//'_shape',real([a%n_rows,a%n_cols],dp));call emit(name//'_ptr',real(a%indptr,dp))
  call emit(name//'_idx',real(a%indices,dp));call emit(name//'_data',a%data)
 end subroutine
 subroutine emit(name,a)
  character(*),intent(in)::name
  real(dp),intent(in)::a(:)
  write(v,*)name,size(a);write(v,'(*(es25.16e3,1x))')a
 end subroutine
end program
