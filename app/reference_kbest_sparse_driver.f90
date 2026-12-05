program reference_kbest_sparse_driver
 use sklearn_common,only:dp
 use sklearn_feature_selection,only:select_k_best
 use sklearn_csc,only:csc_matrix
 use sklearn_sparse,only:csr_matrix
 use sklearn_feature_extraction,only:feature_string
 implicit none
 type(select_k_best)::model
 type(csc_matrix)::x,q,back
 type(csr_matrix)::rows,query,z,train
 type(feature_string),allocatable::names(:),supplied(:)
 real(dp),allocatable::scores(:),pvalues(:),y(:),dense(:,:),dquery(:,:),dz(:,:),dtrain(:,:),restored(:,:)
 integer,allocatable::yi(:),before(:),after(:)
 integer::u,v,fit,storage,action,k,all_k,qk,qall,centered,names_mode,has_p,p,ny,j,ns
 character(1024)::path
 character(32)::text
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
 read(u,*)fit,storage,action,k,all_k,qk,qall,centered,names_mode,has_p,p
 allocate(scores(p),pvalues(p));read(u,*)scores;read(u,*)pvalues
 read(u,*)ny;allocate(y(ny),yi(ny));read(u,*)y;yi=int(y)
 call read_csc(x);call read_csc(q);model=select_k_best(k);model%k_all=all_k/=0;model%center=centered/=0
 rows%n_rows=x%n_rows;rows%n_cols=x%n_cols;rows%indptr=x%indptr;rows%indices=x%indices;rows%data=x%data
 query%n_rows=q%n_rows;query%n_cols=q%n_cols;query%indptr=q%indptr;query%indices=q%indices;query%data=q%data
 if(storage==0)then;dense=x%to_dense();dquery=q%to_dense();end if
 call random_seed(size=ns);allocate(before(ns),after(ns));call random_seed(get=before)
 if(action==3)then
  if(storage==0)then;dz=model%transform(dquery)
  else if(storage==1)then;z=model%transform(query)
  else;z=model%transform(q)
  end if
 end if
 if(fit==0)then
  if(has_p/=0)then;call model%fit_scores(scores,pvalues)
  else;call model%fit_scores(scores)
  end if
  if(action==1)then
   if(storage==0)then;dtrain=model%transform(dense)
   else if(storage==1)then;train=model%transform(rows)
   else;train=model%transform(x)
   end if
  end if
 else
  if(fit==2)model%score_func='chi2'
  if(fit==3)then
   if(storage==0)then
    if(action==1)then;dtrain=model%fit_transform(dense,y)
    else;call model%fit(dense,y)
    end if
   else if(storage==1)then
    if(action==1)then;train=model%fit_transform(rows,y)
    else;call model%fit(rows,y)
    end if
   else
    if(action==1)then;train=model%fit_transform(x,y)
    else;call model%fit(x,y)
    end if
   end if
  else
   if(storage==0)then
    if(action==1)then;dtrain=model%fit_transform(dense,yi)
    else;call model%fit(dense,yi)
    end if
   else if(storage==1)then
    if(action==1)then;train=model%fit_transform(rows,yi)
    else;call model%fit(rows,yi)
    end if
   else
    if(action==1)then;train=model%fit_transform(x,yi)
    else;call model%fit(x,yi)
    end if
   end if
  end if
 end if
 write(v,*)'BEGIN',1;call emit('scores',model%scores_)
 if(allocated(model%pvalues_))then;call emit('pvalues',model%pvalues_)
 else;call emit('pvalues',[real(dp)::])
 end if
 call emit('metadata',real([model%n_features_in_],dp));call emit('fit_support',merge(1._dp,0._dp,model%support_))
 model%k=qk;model%k_all=qall/=0;call emit('support',merge(1._dp,0._dp,model%get_support()))
 call emit('indices',real(model%get_support_indices(),dp))
 if(names_mode==0)then;names=model%get_feature_names_out()
 else
  allocate(supplied(p-merge(1,0,names_mode==2)))
  do j=1,size(supplied);write(text,'(a,i0)')'v',j-1;supplied(j)%text=trim(text);end do
  names=model%get_feature_names_out(supplied)
 end if
 call emit_names(names)
 if(action==1)then
  if(storage==0)then;call emit_dense('train',dtrain)
  else;call emit_csr('train',train)
  end if
 end if
 if(storage==0)then
  dz=model%transform(dquery);call emit_dense('result',dz)
  if(any(model%get_support()))then
   restored=model%inverse_transform(dz);call emit_dense('inverse',restored)
  end if
 else
  if(storage==1)then;z=model%transform(query)
  else;z=model%transform(q)
  end if
  call emit_csr('result',z)
  if(any(model%get_support()))then;back=model%inverse_transform(z);call emit_csc('inverse',back)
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
