program reference_sparse_regression_selection_driver
 use sklearn_common,only:dp
 use sklearn_univariate_selection
 use sklearn_mutual_info,only:r_regression
 use sklearn_csc,only:csc_matrix
 use sklearn_sparse,only:csr_matrix
 use sklearn_feature_extraction,only:feature_string
 implicit none
 class(generic_univariate_select),allocatable::model
 type(csc_matrix)::x,q,back
 type(csr_matrix)::rows,query,z,train
 type(feature_string),allocatable::names(:),supplied(:)
 real(dp),allocatable::scores(:),pvalues(:),correlation(:),y(:)
 integer,allocatable::before(:),after(:)
 integer::u,v,kind,storage,centered,finite,action,names_mode,ny,j,ns
 real(dp)::control
 character(1024)::path
 character(32)::text
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
 read(u,*)kind,storage,centered,finite,action,names_mode,control;read(u,*)ny;allocate(y(ny));read(u,*)y
 call read_csc(x);call read_csc(q)
 rows%n_rows=x%n_rows;rows%n_cols=x%n_cols;rows%indptr=x%indptr;rows%indices=x%indices;rows%data=x%data
 query%n_rows=q%n_rows;query%n_cols=q%n_cols;query%indptr=q%indptr;query%indices=q%indices;query%data=q%data
 select case(kind)
 case(0);allocate(select_percentile::model)
 case(1);allocate(select_fpr::model)
 case(2);allocate(select_fdr::model)
 case(3);allocate(select_fwe::model)
 case(4);allocate(generic_univariate_select::model)
 end select
 model%center=centered/=0;model%mode='k_best';model%percentile=control;model%alpha=control;model%param=control
 call random_seed(size=ns);allocate(before(ns),after(ns));call random_seed(get=before)
 if(storage==0)then
  correlation=r_regression(rows,y,centered/=0,finite/=0)
 else
  correlation=r_regression(x,y,centered/=0,finite/=0)
 end if
 write(v,*)'BEGIN',1;call emit('correlation',correlation)
 if(action==2)then
  if(storage==0)then
   call univariate_regression_scores(rows,y,scores,pvalues,centered/=0,finite/=0)
  else
   call univariate_regression_scores(x,y,scores,pvalues,centered/=0,finite/=0)
  end if
  call emit('scores',scores);call emit('pvalues',pvalues)
 else
  if(storage==0)then
   if(action==1)then
    train=model%fit_transform(rows,y)
   else
    call model%fit(rows,y)
   end if
   z=model%transform(query)
  else
   if(action==1)then
    train=model%fit_transform(x,y)
   else
    call model%fit(x,y)
   end if
   z=model%transform(q)
  end if
  call emit('scores',model%scores_);call emit('pvalues',model%pvalues_)
  call emit('metadata',real([model%n_features_in_],dp));call emit('support',merge(1._dp,0._dp,model%get_support()))
  call emit('indices',real(model%get_support_indices(),dp))
  if(names_mode==0)then
   names=model%get_feature_names_out()
  else
   allocate(supplied(x%n_cols-merge(1,0,names_mode==2)))
   do j=1,size(supplied);write(text,'(a,i0)')'v',j-1;supplied(j)%text=trim(text);end do
   names=model%get_feature_names_out(supplied)
  end if
  call emit_names(names)
  if(action==1)call emit_csr('train',train)
  call emit_csr('result',z)
  if(any(model%get_support()))then
   back=model%inverse_transform(z);call emit_csc('inverse',back)
  end if
 end if
 call emit_csc('input',x);call emit_csc('query',q)
 call random_seed(get=after);call emit('preserved',real([merge(1,0,all(before==after))],dp));write(v,*)'END',1
contains
 subroutine emit_names(names)
  type(feature_string),intent(in)::names(:)
  real(dp),allocatable::codes(:)
  integer::i,j,n,k
  n=0
  do i=1,size(names);n=n+len(names(i)%text)+1;end do
  allocate(codes(n));k=0
  do i=1,size(names)
   do j=1,len(names(i)%text);k=k+1;codes(k)=iachar(names(i)%text(j:j));end do
   k=k+1;codes(k)=0
  end do
  call emit('names',codes)
 end subroutine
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
